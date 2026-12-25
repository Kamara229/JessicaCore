"""K3-007 CPU MoE pilot. No writes to model files. Injected globals: emit, budget."""
import hashlib, os, re, shutil, struct, subprocess, time
from pathlib import Path
import numpy as np

_M37_BLOCKS=(0,4,18,31,47)
_M37_PROJS=("gate","up","down")
_M37_MODES={"c3":(3,8),"v6":(6,16),"v8":(8,8),"v16":(8,16)}
_M37_HEADER=struct.Struct("<4sBBHII32s")


def _m37_exact(f,n):
    v=f.read(n)
    if len(v)!=n:
        raise EOFError("short read of MoE weights")
    return v


def _m37_scan(path,items,folder,until):
    """K36 byte planes and an independent, random-access raw fragment index."""
    import zstandard as zstd
    c=zstd.ZstdCompressor(level=3)
    dc=zstd.ZstdDecompressor()
    seen={};bounds=bytearray();refs=bytearray();meta=bytearray()
    src=packed=duplicates=0
    records=[];groups={}
    # Eight byte-aligned fragments per expert. Compare actual bytes on every
    # digest hit. A mismatch aborts rather than silently aliasing two weights.
    with path.open("rb") as f:
        for t,bs in items:
            if time.monotonic()>=until: break
            n=int(t.n_bytes);offset=int(t.data_offset)
            nfrag=int(t.shape[2])*8
            step=n//nfrag
            if not step or step*nfrag!=n or step%bs:
                raise ValueError("fragment alignment")
            name=t.name.encode()
            meta.extend(struct.pack("<HII",len(name),int(t.tensor_type),nfrag)+name)
            f.seek(offset);left=n;total=64+len(name);tail=b"";cursor=offset
            while left:
                raw=_m37_exact(f,min(left,bs*65536));left-=len(raw)
                plane=np.frombuffer(raw,np.uint8).reshape(-1,bs).T.copy().tobytes()
                z=c.compress(plane)
                back=dc.decompress(z,max_output_size=len(plane))
                if np.frombuffer(back,np.uint8).reshape(bs,-1).T.copy().tobytes()!=raw:
                    raise ValueError("K36 planes do not round trip")
                total+=17+min(len(z),len(raw))
                v=memoryview(tail+raw);stop=len(v)//step*step
                for i in range(0,stop,step):
                    part=v[i:i+step]
                    key=hashlib.sha256(part).digest()
                    idx=seen.get(key)
                    if idx is not None:
                        where,size=struct.unpack_from("<QI",bounds,12*idx)
                        if size!=step or os.pread(f.fileno(),size,where)!=part:
                            raise ValueError("MoE reference mismatch")
                        duplicates+=step
                    else:
                        idx=len(seen);seen[key]=idx
                        bounds.extend(struct.pack("<QI",cursor,step))
                    refs.extend(struct.pack("<I",idx));cursor+=step
                tail=v[stop:].tobytes()
            if tail or cursor!=offset+n: raise ValueError("fragment coverage")
            q=t.tensor_type.name
            src+=n;packed+=total
            records.append((t.name,n,total))
            g=groups.setdefault(q,[0,0,0]);g[0]+=1;g[1]+=n;g[2]+=total
            if len(records)%12==0:
                emit("k37_moe_planes",tensors=len(records),bytes=packed,duplicate_bytes=duplicates)
    index=struct.pack("<4sIII",b"M37I",len(records),len(seen),len(refs)//4)+meta+bounds+refs
    ip=folder/"sources.idx";ip.write_bytes(index)
    if ip.read_bytes()!=index: raise ValueError("reference index readback")
    complete=(len(records)==144 and src==33397145600)
    return dict(tensors=len(records),source_bytes=src,planes_bytes=packed,
        complete=complete,k36_size_reproduced=complete and packed==31606591642,
        by_quant_count_source_planes=groups,fragments=len(refs)//4,unique=len(seen),
        repeated_bytes_verified=duplicates,index_bytes=len(index),index_sha256=hashlib.sha256(index).hexdigest(),
        net_raw_saved_bytes=duplicates-len(index),raw_dedup_projection=src-duplicates+len(index),
        storage="source offsets only, raw dedup and K36 planes are separate alternatives")


def _m37_select(traces,b,ne,frozen=None):
    counts=getattr(traces,"counts",{})
    entries=[];called=0;observed=[]
    for e in range(ne):
        keys=[(b,p,e) for p in _M37_PROJS]
        hits=max(int(counts.get(k,len(traces.get(k,())))) for k in keys)
        observed.append(hits)
        called+=int(hits>0)
        if hits and all(len(traces.get(k,())) for k in keys):
            entries.append((hits,e))
    if frozen is not None:
        original=frozen[str(b)]["expert_tier_calls"]
        if not 0<len(original)<=12 or len(set(row[0] for row in original))!=len(original):
            raise ValueError("invalid frozen expert selection")
        chosen=[]
        for e,tier,_ in original:
            if type(e) is not int or not 0<=e<ne or tier not in ("frequent","middle","rare","unobserved"):
                raise ValueError("invalid frozen expert ID or tier")
            chosen.append((e,tier,observed[e]))
        return chosen,ne-called
    if not entries and called:
        entries=[(observed[e],e) for e in range(ne) if observed[e] and
                 any(len(traces.get((b,p,e),())) for p in _M37_PROJS)]
    entries.sort(key=lambda x:(-x[0],x[1]))
    if not entries:
        # Weight diagnostics only. Never label these as routed examples.
        return [(int(e),"unobserved",0) for e in np.linspace(0,ne-1,min(12,ne),dtype=int)],ne-called
    runs=[]
    for level,ix in zip(("frequent","middle","rare"),np.array_split(np.arange(len(entries)),3)):
        if level=="frequent": ix=ix[:4]
        elif level=="rare": ix=ix[-4:]
        else:
            i=max(0,(len(ix)-4)//2);ix=ix[i:i+4]
        runs.extend((entries[i][1],level,entries[i][0]) for i in ix)
    return runs,ne-called


def _m37_dequantizer(build,folder):
    """Use pinned GGML traits via a small ABI shim, or gguf-py as fallback."""
    import ctypes
    build=Path(build)
    fn=None
    headers=[p/"ggml"/"include" for p in (build.parent,build.parent/"llama",build.parent/"llama.cpp")]
    libs=list((build/"bin").glob("libggml-base.so*"))
    header=next((h for h in headers if (h/"ggml.h").is_file()),None)
    if libs and header:
        cpp=folder/"reader.cpp";lib=folder/"reader.so"
        cpp.write_text(r"""
#include "ggml.h"
extern "C" int m37(int type,const void* src,int64_t nbytes,float* dst,int64_t n) {
    if(type < 0 || type >= GGML_TYPE_COUNT || n<=0) return 0;
    auto t=ggml_get_type_traits((ggml_type)type);
    if(!t || !t->to_float || t->blck_size<=0 || n%t->blck_size ||
        n/t->blck_size*t->type_size!=(size_t)nbytes) return 0;
    t->to_float(src,dst,n);
    return 1;
}
""")
        try:
            subprocess.run(["g++","-std=c++17","-O2","-fPIC","-shared","-I",str(header),str(cpp),
                str(libs[0]),"-Wl,-rpath,"+str(libs[0].parent),"-o",str(lib)],check=True,timeout=30,capture_output=True)
            fn=ctypes.CDLL(str(lib)).m37
            fn.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_int64,ctypes.c_void_p,ctypes.c_int64]
            fn.restype=ctypes.c_int
        except (OSError,subprocess.SubprocessError) as ex:
            emit("k37_moe_python_fallback",reason=str(ex)[:150])
            fn=None
    used={}
    def read(f,t,e):
        cols,rows,ne=map(int,t.shape);step=int(t.n_bytes)//ne
        if step*ne!=int(t.n_bytes) or not 0<=e<ne: raise ValueError("bad expert offsets")
        f.seek(int(t.data_offset)+step*e)
        raw=np.frombuffer(_m37_exact(f,step),np.uint8)
        w=np.empty((rows,cols),np.float32)
        if fn and fn(int(t.tensor_type),raw.ctypes.data,step,w.ctypes.data,w.size):
            used[t.tensor_type.name]="ggml"
        else:
            from gguf.quants import dequantize
            w=dequantize(raw.reshape(rows,-1),t.tensor_type).reshape(rows,cols).astype(np.float32)
            used[t.tensor_type.name]="gguf-py"
        if not np.isfinite(w).all(): raise ValueError("nonfinite MoE weights")
        return w
    return read,used


def _m37_nearest(x,book):
    # Bound working set even for 256-centroid codebooks.
    ix=np.empty(len(x),np.uint8)
    norm=(book*book).sum(axis=1)*np.float32(.5)
    for lo in range(0,len(x),4096):
        scores=x[lo:lo+4096]@book.T
        scores-=norm
        ix[lo:lo+len(scores)]=np.argmax(scores,axis=1)
    return ix


def _m37_pack(w,bits,dim,seed):
    """Per-slice dictionary. Same FP16 scale policy per 512 contiguous weights."""
    rows,cols=w.shape
    if not np.isfinite(w).all() or w.size%512 or cols%dim:
        raise ValueError("invalid slice shape/data")
    # Snap normalized values to a power-of-two grid. Products, dot products
    # and the Lloyd accumulations are exactly representable in float32.
    blocks=w.reshape(-1,512).astype(np.float64)
    scale=np.sqrt(np.mean(blocks*blocks,axis=1,keepdims=True))
    x=np.rint(np.clip(blocks/np.maximum(scale,1e-12),-4,4)*128).astype(np.float32).reshape(-1,dim)/128
    rng=np.random.default_rng(seed)
    sample=x[rng.choice(len(x),min(8192,len(x)),replace=False)]
    k=1<<bits
    book=sample[rng.choice(len(sample),k,replace=len(sample)<k)].copy()
    for _ in range(5):
        code=_m37_nearest(sample,book)
        sums=np.zeros_like(book)
        np.add.at(sums,code,sample)
        count=np.bincount(code,minlength=k)
        nz=count>0
        book[nz]=np.rint(sums[nz]*128/count[nz,None])/128
    book=book.astype("<f2").astype(np.float32)
    ids=_m37_nearest(x,book)
    y=book[ids].reshape(-1,512).astype(np.float64)
    scale=((blocks*y).sum(axis=1)/np.maximum((y*y).sum(axis=1),1e-12)).astype("<f2")
    if not np.isfinite(scale).all(): raise ValueError("FP16 scale overflow")
    data=ids.tobytes() if bits==8 else np.packbits(
        (ids[:,None]>>np.arange(bits,dtype=np.uint8))&1,bitorder="little").tobytes()
    body=book.astype("<f2").tobytes()+scale.tobytes()+data
    prefix=struct.pack("<4sBBHII",b"M37V",bits,dim,512,rows,cols)
    return prefix+hashlib.sha256(prefix+body).digest()+body


def _m37_unpack(blob):
    magic,bits,dim,block,rows,cols,digest=_M37_HEADER.unpack_from(blob)
    if magic!=b"M37V" or (bits,dim) not in _M37_MODES.values() or block!=512:
        raise ValueError("unknown MoE codec")
    n=rows*cols;size=_M37_HEADER.size
    if not n or n%512 or cols%dim or len(blob)!=size+2*((1<<bits)*dim+n//512)+n//dim*bits//8:
        raise ValueError("bad MoE record length")
    if hashlib.sha256(blob[:size-32]+blob[size:]).digest()!=digest:
        raise ValueError("bad MoE record checksum")
    book=np.frombuffer(blob,"<f2",(1<<bits)*dim,size).reshape(-1,dim).astype(np.float32)
    size+=2*book.size
    scale=np.frombuffer(blob,"<f2",n//512,size).astype(np.float32)
    raw=np.frombuffer(blob,np.uint8,offset=size+2*scale.size)
    ids=raw if bits==8 else np.unpackbits(raw,bitorder="little").reshape(-1,bits)@(1<<np.arange(bits,dtype=np.uint8))
    y=book[ids].reshape(-1,512)*scale[:,None]
    if not np.isfinite(y).all(): raise ValueError("nonfinite decoded MoE")
    return y.reshape(rows,cols)


def _m37_refine(w,base):
    # Reassign C3 indices given the fitted scales, then spend the 1,920
    # bytes saved vs V6 on the 96 most distorted groups (u32 + 8 fp16).
    # Both decisions use source weights only, never the trace responses.
    z=_m37_unpack(base)
    if _M37_HEADER.unpack_from(base)[1:3]!=(3,8): raise ValueError("expected C3")
    n=w.size//512
    book=np.frombuffer(base,"<f2",64,_M37_HEADER.size).reshape(8,8).astype(np.float32)
    start=_M37_HEADER.size+128
    s=np.frombuffer(base,"<f2",n,start).astype(np.float32)
    groups=w.reshape(n,64,8)
    norm=groups/np.where(s==0,1,s)[:,None,None]
    ids=_m37_nearest(norm.reshape(-1,8).astype(np.float64),book.astype(np.float64))
    data=np.packbits((ids[:,None]>>np.arange(3,dtype=np.uint8))&1,bitorder="little").tobytes()
    prefix=base[:_M37_HEADER.size-32]
    body=base[_M37_HEADER.size:start+2*n]+data
    blob=prefix+hashlib.sha256(prefix+body).digest()+body
    fresh=_m37_unpack(blob)
    changed=int(np.count_nonzero((fresh!=z).reshape(-1,8).any(axis=1)))
    errors=((w-fresh).reshape(-1,8).astype(np.float64)**2).sum(axis=1)
    keep=np.argsort(-errors,kind="stable")[:96]
    corr=np.empty(len(keep),dtype=[("i","<u4"),("v","<f2",(8,))])
    corr["i"]=keep;corr["v"]=w.reshape(-1,8)[keep]
    return blob+corr.tobytes(),changed,fresh


def _m37_unwrap_refine(blob):
    # Fixed 96 x 20 byte correction tail; complete file hash is checked
    # against the in-memory encoder before any corrective data is read.
    z=_m37_unpack(blob[:-1920])
    a=np.frombuffer(blob[-1920:],dtype=[("i","<u4"),("v","<f2",(8,))])
    if len(np.unique(a["i"]))!=96 or int(a["i"].max())>=z.size//8 or not np.isfinite(a["v"]).all():
        raise ValueError("invalid correction index")
    z.reshape(-1,8)[a["i"]]=a["v"]
    return z


def _m37_error(a,b):
    err=np.linalg.norm((a-b).astype(np.float64),axis=1)
    den=np.linalg.norm(a.astype(np.float64),axis=1)
    if not np.isfinite(err).all() or not np.isfinite(den).all(): raise ValueError("invalid MoE output")
    return [(float(e/max(d,1e-9)),float(e)) for e,d in zip(err,den)]


def _m37_summary(values):
    if not values: return dict(n=0)
    v=np.array(values)
    return dict(n=len(v),mean=round(float(v[:,0].mean()),6),p95=round(float(np.percentile(v[:,0],95)),6),
                abs_p95=round(float(np.percentile(v[:,1],95)),6))


def _m37_joint(g,u,d,x):
    a=x@g.T
    return ((a/(1+np.exp(np.clip(-a,-80,80))))*(x@u.T))@d.T


def _m37_probe(root,build,f,tensors,traces,todo,until):
    from contextlib import nullcontext
    try:
        from threadpoolctl import threadpool_limits
        pool=threadpool_limits(limits=1,user_api="blas")
    except ImportError:
        pool=nullcontext()
    read,backend=_m37_dequantizer(build,root)
    live=shutil.disk_usage(root).free>=3_000_000_000
    modes=dict(_M37_MODES,c3_refine=(3,8))
    for m in list(modes)+["ref"]:
        (root/m).mkdir(exist_ok=True)
    out={};metric={};timing={};archive={};manifest={};stored={}
    for m in modes:
        metric[m]={};timing[m]=[0.,0.];archive[m]=0;manifest[m]=hashlib.sha256()
    done=0;weights=0;traced=0;changed=0;reassigned=[]
    with pool:
        for b,e,tier in todo:
            if time.monotonic()>=until: break
            budget(60)
            originals={};vectors={}
            for p in _M37_PROJS:
                w=read(f,tensors[b,p],e)
                originals[p]=w
                v=traces.get((b,p,e),())
                if len(v):
                    z=np.asarray(v[:12],np.float32)
                    if z.ndim==2 and z.shape[1]==w.shape[1] and np.isfinite(z).all():
                        vectors[p]=z
            paired=vectors.get("gate",vectors.get("up"))
            g,u,d=[originals[p] for p in _M37_PROJS]
            if paired is not None: ref=_m37_joint(g,u,d,paired)
            traced+=int(len(vectors)==3)
            for m,(bits,dim) in modes.items():
                vals=metric[m];restored={}
                for pi,p in enumerate(_M37_PROJS):
                    name=f"{b}_{p}_{e}";w=originals[p]
                    t0=time.monotonic()
                    if m=="c3_refine":
                        base=(root/"c3"/(name+".m37")).read_bytes()
                        blob,reindexed,before_correct=_m37_refine(w,base)
                        changed+=reindexed
                        reassigned.extend(_m37_error(w.reshape(1,-1),before_correct.reshape(1,-1)))
                    else:
                        blob=_m37_pack(w,bits,dim,3700000+b*2048+e*3+pi)
                    file=root/m/(name+".m37")
                    file.write_bytes(blob)
                    stored_blob=file.read_bytes()
                    if stored_blob!=blob: raise ValueError("MoE write mismatch")
                    blob=stored_blob
                    archive[m]+=len(blob)
                    manifest[m].update(name.encode()+hashlib.sha256(blob).digest())
                    t1=time.monotonic();z=restored[p]=_m37_unwrap_refine(blob) if m=="c3_refine" else _m37_unpack(blob)
                    timing[m][0]+=t1-t0;timing[m][1]+=time.monotonic()-t1
                    if live and m in ("v6","c3"):
                        (root/m/(name+".bin")).write_bytes(z.astype("<f4",copy=False).tobytes())
                        if b==0 and m=="c3":
                            (root/"ref"/(name+".bin")).write_bytes(w.astype("<f4",copy=False).tobytes())
                    vals.setdefault("weights",[]).extend(_m37_error(w.reshape(1,-1),z.reshape(1,-1)))
                    if p in vectors:
                        x=vectors[p]
                        vals.setdefault(p,[]).extend(_m37_error(x@w.T,x@z.T))
                if paired is not None:
                    a,c,h=[restored[p] for p in _M37_PROJS]
                    for tag,combo in [("gate_only",(a,u,d)),("up_only",(g,c,d)),("down_only",(g,u,h)),("joint",(a,c,h))]:
                        delta=_m37_error(ref,_m37_joint(*combo,paired))
                        vals.setdefault(tag,[]).extend(delta)
                        if tag=="joint":
                            vals.setdefault(tier,[]).extend(delta)
                            vals.setdefault("block_"+str(b),[]).extend(delta)
            weights+=sum(w.size for w in originals.values());done+=1
            stored.setdefault(str(b),[]).append(e)
            if done%4==0 or done==len(todo):
                emit("k37_experts",completed=done,planned=len(todo),last_block=b,
                     joint={m:_m37_summary(v.get("joint",[])) for m,v in metric.items()})
    for m,v in metric.items():
        out[m]=dict(bytes=archive[m],bpp=round(8*archive[m]/weights,7) if weights else None,
                    manifest_sha256=manifest[m].hexdigest(),
                    pack_io_s=round(timing[m][0],3),decode_s=round(timing[m][1],3),
                    errors={k:_m37_summary(a) for k,a in v.items()})
        emit("k37_moe_format",mode=m,**out[m])
    return dict(experts=done,slices=done*3,parameters=weights,complete=done==len(todo),
                traced_experts=traced,refinement=dict(reassigned_groups=changed,groups=weights//8,
                    weight_error_before_corrections=_m37_summary(reassigned),extra_groups_per_slice=96,
                    bytes_equal_v6=archive["c3_refine"]==archive["v6"]),
                modes=out,backend=backend,live_files=stored if live else {},
                ref_block=0 if live and "0" in stored else None,
                joint_proxy="local SwiGLU on gate or up input, excludes routing and downstream layers",
                bytes_scope="packed files incl dictionaries, FP16 scales, checksum headers. Excludes FP32 hook scratch")


def moe37(root,build,mfile,traces,limit,skip_audit=False,frozen=None):
    from gguf import GGUFReader
    from gguf.constants import GGML_QUANT_SIZES
    t0=time.monotonic();limit=max(0,min(limit,budget(60)))
    path=Path(mfile);folder=Path(root)/"moe37";folder.mkdir(exist_ok=False)
    reader=GGUFReader(str(path));items=[];tensors={}
    for t in reader.tensors:
        match=re.fullmatch(r"blk\.(\d+)\.ffn_(down|gate|up)_exps\.weight",t.name)
        if match:
            key=(int(match[1]),match[2])
            if key in tensors or len(t.shape)!=3 or int(t.shape[2])!=512:
                raise ValueError("unexpected MoE tensor "+t.name)
            tensors[key]=t;items.append((t,int(GGML_QUANT_SIZES[t.tensor_type][1])))
    if len(items)!=144 or sum(int(t.n_bytes) for t,_ in items)!=33397145600:
        raise ValueError("K36 expert inventory mismatch")
    selected={};todo=[]
    for b in _M37_BLOCKS:
        rows,missing=_m37_select(traces,b,512,frozen)
        selected[str(b)]=dict(uncalled=missing,expert_tier_calls=rows)
        todo.extend((b,e,tier) for e,tier,_ in rows)
    emit("k37_selection",blocks=selected)
    scan=dict(skipped=True,complete=False) if skip_audit else _m37_scan(path,items,folder,t0+limit*.5)
    emit("k37_moe_scan",**scan)
    with path.open("rb") as f:
        pilot=_m37_probe(folder,Path(build),f,tensors,traces,todo,t0+limit)
    return dict(scan=scan,selected=selected,selection_frozen=frozen is not None,
                pilot=pilot,elapsed_s=round(time.monotonic()-t0,2))
