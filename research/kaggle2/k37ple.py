"""K37A, little-endian. Compiled into the CPU payload after the K36 codec."""
import shutil

def _p37_header(n, book, levels):
    assert book.shape == (32, 4) and levels.shape == (256,)
    assert np.isfinite(book).all() and np.isfinite(levels).all()
    assert levels[0] >= 0 and np.all(levels[1:] >= levels[:-1])
    return (struct.pack("<4s5I", b"K37A", 160, 4, 5, n, 32)
            + book.astype("<f2").tobytes() + levels.astype("<f2").tobytes())

def _p37_scale(a):
    return a[:, :2].copy().view("<f2").reshape(-1).astype(np.float32)

def _p37_levels(a):
    # Fit on calibration scales only. Preserve zero, reserve upper tail levels.
    s = _p37_scale(a).astype(np.float64)
    assert np.isfinite(s).all() and s.min() >= 0 and s.max() > 0
    levels = np.quantile(s, np.linspace(0, 1, 248))
    levels[0] = 0.
    for _ in range(24):
        ids = np.searchsorted((levels[:-1]+levels[1:])*.5, s)
        count = np.bincount(ids, minlength=len(levels))
        total = np.bincount(ids, weights=s, minlength=len(levels))
        np.divide(total, count, out=levels, where=count>0)
        levels[0], levels[-1] = 0., s.max()
        levels.sort()
    tail = np.minimum(s.max()*np.geomspace(1., 4., 9)[1:], 65504.)
    return np.r_[levels, tail].astype("<f2")

def _p37_compact(a, levels):
    centers = levels.astype(np.float32)
    ids = np.searchsorted((centers[:-1]+centers[1:])*.5, _p37_scale(a))
    return np.column_stack((ids.astype(np.uint8), a[:, 2:]))

def _p37_unpack(a, book, levels):
    # Independent decode from the serialized one-byte index and unchanged K36 codes.
    sc = levels[a[:,0]].astype(np.float32)[:,None]
    groups = np.unpackbits(a[:,1:],axis=1,bitorder="little").reshape(len(a),40,5)
    ids = groups @ np.array([1,2,4,8,16], np.uint8)
    return book[ids].astype(np.float32).reshape(-1,160)*sc

def _p37_metrics(x, decoded):
    err = np.linalg.norm(x-decoded,axis=1)
    ref = np.linalg.norm(x,axis=1)
    assert np.isfinite(err).all() and np.linalg.norm(ref)>0
    rel = err/np.maximum(ref,1e-12)
    return dict(relative_rmse=float(np.linalg.norm(err)/np.linalg.norm(ref)),
                p95=float(np.percentile(rel,95)), p99=float(np.percentile(rel,99)),
                cosine=float(np.sum(x*decoded,dtype=np.float64)/
                             max(float(np.linalg.norm(x))*float(np.linalg.norm(decoded)),1e-20)))

def _p37_pilots(root, xtr, xh, n):
    # Use the existing K35 encoder. Strip its sparse row directory when
    # modelling a dense table. These are codec tests only, never generation.
    results = {}
    for d in (4,8):
        book = train_zip(xtr,d,4)
        stride = 2+80//d
        path = root/("k37_pilot_%d.bin"%stride)
        def sample(x):
            ids = np.arange(len(x), dtype="<u4")
            zip_pack(path, ids, x, book, 4)
            buf = path.read_bytes()
            path.unlink()
            return np.frombuffer(buf, np.uint8, offset=24+book.nbytes+ids.nbytes).reshape(len(x),stride)
        a = sample(xh)
        codes = np.empty((len(xh),160//d), np.uint8)
        codes[:,::2], codes[:,1::2] = a[:,2:] & 15, a[:,2:] >> 4
        q = book[codes].astype(np.float32).reshape(len(xh),160)
        for indexed in ([False,True] if d==8 else [False]):
            rowsize = stride-int(indexed)
            if indexed:
                levels = _p37_levels(sample(xtr))
                encoded = _p37_compact(a,levels)
                scales = levels[encoded[:,0]].astype(np.float32)
            else:
                encoded, scales = a, _p37_scale(a)
            assert encoded.shape == (len(xh),rowsize)
            overhead = 24+book.nbytes+512*int(indexed)
            results[str(rowsize)] = dict(row_bytes=rowsize, dimension=d, bits=4,
                scale_bits=8 if indexed else 16, sample_payload_bytes=encoded.nbytes,
                projected_ple_bytes=overhead+n*rowsize,
                book_sha256=hashlib.sha256(book.tobytes()).hexdigest(),
                **_p37_metrics(xh,q*scales[:,None]))
    return results

def _p37_write(root, shard, offset, n, book, levels, pack, decode, chunk=65536):
    """Stream the actual archive, hash the parent in parallel, read back the child."""
    size = 792+26*n
    assert shutil.disk_usage(root).free > size+512_000_000
    archive = root/"ple.k37"
    h = _p37_header(n,book,levels)
    digest = hashlib.sha256(h)
    parent = hashlib.sha256(header(n,book))
    with shard.open("rb") as f, archive.open("wb") as w:
        f.seek(offset)
        w.write(h)
        for i in range(0,n,chunk):
            budget(1800)
            count = min(chunk,n-i)
            x = decode(f.read(count*90),count)
            old = pack(x,book)
            parent.update(old.tobytes())
            buf = _p37_compact(old,levels).tobytes()
            assert len(buf)==count*26
            w.write(buf)
            digest.update(buf)
            if i%(chunk*128)==0:
                emit("k37_pack", rows=i+count, bytes=w.tell())
    assert archive.stat().st_size == size
    with archive.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").digest()==digest.digest()
    return archive,digest.hexdigest(),parent.hexdigest()

def ple37(root,shard,reader,book,do_full):
    from gguf import GGMLQuantizationType
    from gguf.quants import dequantize
    root,shard = Path(root),Path(shard)
    book = np.ascontiguousarray(book,dtype="<f2")
    assert book.shape==(32,4) and np.isfinite(book).all()
    t = next(v for v in reader.tensors if v.name=="per_layer_token_embd.weight")
    n,offset = int(t.shape[1]),int(t.data_offset)
    assert list(t.shape)==[160,320001536] and t.tensor_type==GGMLQuantizationType.IQ4_NL
    assert t.n_bytes==n*90 and shard.stat().st_size>=offset+n*90
    def decode(raw,count):
        a=np.frombuffer(raw,np.uint8).reshape(count,90)
        return dequantize(a,GGMLQuantizationType.IQ4_NL).reshape(count,160).astype(np.float32,copy=False)
    # Same block grid as K36. Exclude every block previously used by either K36 phase.
    grid=np.arange(10000,n-16000,16384)
    used=np.concatenate([np.random.default_rng(seed).choice(grid,6,replace=False)
                         for seed in (35005,45005)])
    blocks=np.random.default_rng(37007).choice(np.setdiff1d(grid,used),56,replace=False)
    tr,ho=sorted(map(int,blocks[:16])),sorted(map(int,blocks[16:]))
    def read(starts):
        with shard.open("rb") as f:
            data=[]
            for pos in starts:
                f.seek(offset+pos*90)
                data.append(decode(f.read(512*90),512))
        return np.concatenate(data)
    xtr,xh=read(tr),read(ho)
    pack=get_encoder(root,ENCODER)
    levels=_p37_levels(pack(xtr,book))
    old=pack(xh,book)
    packed=_p37_compact(old,levels)
    assert np.array_equal(packed[:,1:],old[:,2:])
    reference=unpack_dense(old,book)
    decoded=_p37_unpack(packed,book,levels)
    stats_a=_p37_metrics(xh,decoded)
    stats_k36=_p37_metrics(xh,reference)
    assert stats_a["relative_rmse"]<.8
    candidates=_p37_pilots(root,xtr,xh,n)
    candidates["27"]=dict(row_bytes=27,projected_ple_bytes=280+n*27,**stats_k36)
    candidates["26"]=dict(row_bytes=26,projected_ple_bytes=792+n*26,
                           vs_k36=_p37_metrics(reference,decoded),**stats_a)
    stats=dict(format="K37A",rows=n,row_bytes=26,header_bytes=792,bytes=None,sha256=None,
               original_ple_bytes=n*90,projected_ple_bytes=792+n*26,
               projected_model_bytes=66379180698-n*90+792+n*26,
               book_sha256=hashlib.sha256(book.tobytes()).hexdigest(),
               scale_sha256=hashlib.sha256(levels.tobytes()).hexdigest(),
               holdout_rmse=stats_a["relative_rmse"],train_rows=len(xtr),holdout_rows=len(xh),
               split_seed=37007,block_rows=512,candidates=candidates,full=False)
    emit("k37_holdout",**stats)
    if not do_full:
        return None,stats
    path,digest,parent=_p37_write(root,shard,offset,n,book,levels,pack,decode)
    # Independently re-read the table and all held-out payloads at their true offsets.
    with path.open("rb") as f:
        hdr=f.read(792)
        assert hdr==_p37_header(n,book,levels)
        samples=[]
        for pos in ho:
            f.seek(792+pos*26)
            samples.append(f.read(512*26))
    actual=np.frombuffer(b"".join(samples),np.uint8).reshape(-1,26)
    assert np.array_equal(actual,packed)
    y=_p37_unpack(actual,np.frombuffer(hdr[24:280],"<f2").reshape(32,4),
                  np.frombuffer(hdr[280:],"<f2"))
    assert np.array_equal(y,decoded)
    stats.update(bytes=path.stat().st_size,sha256=digest,k36_sha256=parent,
                 readback_rows=len(actual),full=True)
    emit("k37_dense",**stats)
    return path,stats
