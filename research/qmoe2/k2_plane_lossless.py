"""C2P: K2-Plane lossless encoding of the accepted Q1 physical payload.
Preserve every original byte, including NPY and ZIP headers. Packed decode only,
never FP32 weight reconstruction. Measure archive/index bytes explicitly.
"""
import argparse,hashlib,io,json,lzma,struct,zlib,zipfile,time,shutil,gc,subprocess
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
import n1_native_runtime as N
import q1_scale_training as Q

CHUNK=1024*1024
def sha(x):return hashlib.sha256(x).hexdigest()
def emit(tag,obj):print(tag,json.dumps(obj,ensure_ascii=False),flush=True)
def planes(x,width):
    a=np.frombuffer(x,np.uint8)
    return a.reshape(-1,width).T.copy().tobytes()
def unplanes(x,width):
    return np.frombuffer(x,np.uint8).reshape(width,-1).T.copy().tobytes()
def bitplanes(x):
    a=np.frombuffer(x,np.uint8)
    return np.packbits(np.unpackbits(a,bitorder="little").reshape(-1,8).T,axis=1,bitorder="little").tobytes()
def unbitplanes(x):
    return np.packbits(np.unpackbits(np.frombuffer(x,np.uint8).reshape(8,-1),axis=1,bitorder="little").T.reshape(-1),bitorder="little").tobytes()
def encode(x,width):
    opts=[("raw",x),("zlib",zlib.compress(x,6)),("xz",lzma.compress(x,preset=2))]
    if width>1 and len(x)%width==0:opts.append(("plane"+str(width),lzma.compress(planes(x,width),preset=2)))
    if len(x)%8==0:opts.append(("bitplane",lzma.compress(bitplanes(x),preset=2)))
    return min(opts,key=lambda y:len(y[1]))
def decode(codec,p):
    if codec=="raw":return p
    if codec=="zlib":return zlib.decompress(p)
    raw=lzma.decompress(p)
    if codec=="xz":return raw
    if codec=="bitplane":return unbitplanes(raw)
    if codec.startswith("plane"):return unplanes(raw,int(codec[5:]))
    raise ValueError(codec)
def ranges(path,data):
    if path.suffix!=".npz":return [(0,len(data),1,path.name)]
    spans=[]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for i in z.infolist():
            assert i.compress_type==zipfile.ZIP_STORED
            off=i.header_offset
            assert data[off:off+4]==b"PK\x03\x04"
            a,b=struct.unpack_from("<HH",data,off+26)
            start=off+30+a+b
            end=start+i.file_size
            f=io.BytesIO(data[start:end])
            version=np.lib.format.read_magic(f)
            # NumPy 2.3 removed the private reader from numpy.lib.format.
            # Public readers preserve the exact stream position at the start of data.
            if version==(1,0):
                shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
            elif version==(2,0):
                shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
            else:
                raise ValueError(f"Unsupported NPY version {version}; refusing unverified archive")
            payload=start+f.tell()
            assert end-payload==int(np.prod(shape))*dtype.itemsize
            spans.append((payload,end,max(dtype.itemsize,1),i.filename))
    spans.sort()
    result=[];prev=0
    for a,b,w,name in spans:
        assert prev<=a<=b<=len(data)
        if a>prev:result.append((prev,a,1,"container"))
        result.append((a,b,w,name));prev=b
    if prev<len(data):result.append((prev,len(data),1,"container"))
    return result
def encode_file(path,out):
    raw=path.read_bytes()
    chunks=[];stats={}
    for start,end,w,name in ranges(path,raw):
        for a in range(start,end,CHUNK):
            x=raw[a:min(a+CHUNK,end)]
            codec,p=encode(x,w)
            assert decode(codec,p)==x
            chunks.append(({"codec":codec,"raw":len(x),"encoded":len(p),"sha256":sha(x)},p))
            st=stats.setdefault(codec,{"chunks":0,"raw":0,"encoded":0})
            st["chunks"]+=1;st["raw"]+=len(x);st["encoded"]+=len(p)
    header=json.dumps({"name":path.name,"raw":len(raw),"sha256":sha(raw),"chunks":[c for c,p in chunks]},separators=(",",":")).encode()
    with out.open("wb") as f:
        f.write(b"C2P1"+struct.pack("<I",len(header))+header)
        for c,p in chunks:f.write(p)
    return {"name":path.name,"raw_bytes":len(raw),"encoded_bytes":out.stat().st_size,"payload_bytes":sum(len(p) for c,p in chunks),"sha256":sha(raw),"codecs":stats}
def restore_file(src,dest):
    with src.open("rb") as f:
        assert f.read(4)==b"C2P1"
        h=json.loads(f.read(struct.unpack("<I",f.read(4))[0]))
        assert h["name"]==dest.name
        with dest.open("wb") as out:
            for c in h["chunks"]:
                x=decode(c["codec"],f.read(c["encoded"]))
                assert len(x)==c["raw"] and sha(x)==c["sha256"]
                out.write(x)
        assert not f.read(1)
    assert dest.stat().st_size==h["raw"] and N.sha(dest)==h["sha256"]
def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    pack=a.out/"archive";pack.mkdir()
    restored=a.out/"restored";restored.mkdir()
    m=Q.read(a.bundle/"manifest.json")
    for n,h in m["files"].items():assert N.sha(a.bundle/n)==h
    assert m["source_effective_bytes"]==162023108
    byfile={l["file"]:l["layer"] for l in m["layers"]}
    files=sorted(p for p in a.bundle.iterdir() if p.is_file())
    assert set(byfile)<=set(p.name for p in files)
    rows=[]
    for p in sorted(files,key=lambda p:(byfile.get(p.name,100),p.name)):
        dst=pack/(p.name+".c2p")
        r=encode_file(p,dst)
        # Store raw when framing and entropy overhead outweigh benefit.
        if dst.stat().st_size>=p.stat().st_size:
            dst.unlink();dst=pack/p.name;shutil.copyfile(p,dst)
            r.update({"encoded_bytes":dst.stat().st_size,"payload_bytes":dst.stat().st_size,"storage":"raw"})
            shutil.copyfile(dst,restored/p.name)
        else:
            r["storage"]="c2p1";restore_file(dst,restored/p.name)
        assert N.sha(restored/p.name)==N.sha(p)
        r["layer"]=byfile.get(p.name);r["archive_file"]=dst.name
        rows.append(r);emit("C2P_FILE",r)
    # Index overhead is included. Each physical file can be restored independently.
    index={"format":"C2P1","source_q1_artifact":16693418538,"files":[{"name":r["name"],"archive_file":r["archive_file"],"sha256":r["sha256"],"storage":r["storage"]} for r in rows]}
    (pack/"index.json").write_text(json.dumps(index,separators=(",",":")))
    assert all(N.sha(restored/r["name"])==r["sha256"] for r in rows)
    # Native parity check after exact decode back to packed integer weights.
    # Recompile outside restored bundle, so original file hashes stay intact.
    lib=a.out/"native.so"
    subprocess.run(["gcc","-O3","-march=native","-ffp-contract=off","-fopenmp","-shared","-fPIC",str(restored/"n1_packed_kernel.c"),"-o",str(lib)],check=True)
    model,k,info=N.load(restored,lib,True)
    tok=AutoTokenizer.from_pretrained(restored,local_files_only=True);eos=Q.eos_list(restored)
    a.mode="candidate_native"
    legacy=Q.legacy(a,model,tok,eos)
    ref=Q.read(a.parent_report/"candidate_native.json")
    assert [r["id"] for r in legacy]==[r["id"] for r in ref["legacy"]]
    legacy_exact=sum(r["tokens"]==s["tokens"] for r,s in zip(legacy,ref["legacy"]))
    tests=Q.read(a.corpus/"audit.json")
    nat=Q.evaluate(model,tok,eos,tests)
    assert [r["id"] for r in nat]==[r["id"] for r in ref["rows"]]
    exact=sum(r["tokens"]==s["tokens"] for r,s in zip(nat,ref["rows"]))
    physical=sum(r["raw_bytes"] for r in rows);arch=sum(p.stat().st_size for p in pack.iterdir())
    weight_names=set(byfile)|{"side_bf16.npz"}
    weights=sum(r["raw_bytes"] for r in rows if r["name"] in weight_names)
    compressed=sum(r["encoded_bytes"] for r in rows if r["name"] in weight_names)
    index_bytes=(pack/"index.json").stat().st_size
    result={"all_files_byte_exact":True,"legacy_exact":legacy_exact,"audit_exact":exact,"native_fp32_2d_parameters":info["fp32_2d_parameters"],"native_packed_matrices":info["packed_matrices"],"source_effective_bytes":m["source_effective_bytes"],"source_weight_archive_bytes":weights,"compressed_weight_archive_bytes":compressed,"index_bytes":index_bytes,"source_bundle_bytes":physical,"compressed_bundle_bytes":arch,"source_bundle_bpp":8*physical/m["parameters_unique"],"compressed_bundle_bpp":8*arch/m["parameters_unique"],"weight_archive_bpp_including_full_index":8*(compressed+index_bytes)/m["parameters_unique"],"quality":Q.summary(nat),"layer_files":rows,"accepted":legacy_exact==67 and exact==1000 and info["fp32_2d_parameters"]==0 and arch<physical,"limitation":"archive storage reduction; packed integer arrays decoded on load, no runtime RAM reduction claimed"}
    Q.write(a.out/"C2P_FINAL.json",result)
    Q.write(a.out/"native_legacy.json",legacy)
    Q.write(a.out/"native_audit.json",nat)
    emit("C2P_FINAL",{k:v for k,v in result.items() if k!="layer_files"})
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("bundle","parent-report","source-report","corpus","out"):p.add_argument("--"+x,type=Path,required=True)
    main(p.parse_args())
