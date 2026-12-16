"""Build a sparse GGUF shard directly from a pinned HTTP byte stream.

Archive writer is supplied by caller; it must verify each encoded block
and return only after durable archive commit. No second full shard.
"""
import hashlib, os, struct, tempfile
from pathlib import Path

def build_sparse(source, destination, size, regions, archive_writer, chunk=8*1024*1024):
    destination=Path(destination)
    regions=sorted(regions)
    assert size>0 and chunk>0
    end=0
    for offset,length,name in regions:
        if offset<end or length<=0 or offset+length>size:
            raise ValueError("invalid or overlapping tensor ranges")
        end=offset+length
    destination.parent.mkdir(parents=True,exist_ok=True)
    tmp=destination.with_name(destination.name+".partial")
    if destination.exists(): raise FileExistsError(destination)
    whole=hashlib.sha256(); outside=hashlib.sha256(); records=[]
    pos=0
    def consume(n, sink, digest):
        nonlocal pos
        while n:
            data=source.read(min(chunk,n))
            if not data: raise EOFError("short source at "+str(pos))
            if len(data)>n: raise ValueError("oversized read")
            whole.update(data);digest.update(data);sink(data)
            pos+=len(data);n-=len(data)
    try:
        with tmp.open("xb") as dst:
            for offset,length,name in regions:
                consume(offset-pos,dst.write,outside)
                digest=hashlib.sha256()
                with archive_writer(name,length) as writer:
                    consume(length,writer.write,digest)
                if writer.source_sha256!=digest.hexdigest() or not writer.byte_exact:
                    raise ValueError("archive verification failed: "+name)
                dst.seek(length,os.SEEK_CUR)
                records.append(dict(name=name,offset=offset,length=length,sha256=digest.hexdigest()))
            consume(size-pos,dst.write,outside)
            if source.read(1): raise ValueError("source longer than manifest")
            dst.truncate(size);dst.flush();os.fsync(dst.fileno())
        check=hashlib.sha256()
        with tmp.open("rb") as f:
            pos=0
            for offset,length,name in regions+[(size,0,"end")]:
                left=offset-pos
                while left:
                    data=f.read(min(chunk,left))
                    if not data: raise EOFError("short sparse shard")
                    check.update(data);left-=len(data)
                left=length
                while left:
                    data=f.read(min(chunk,left))
                    if not data or any(data): raise ValueError("nonzero omitted range")
                    left-=len(data)
                pos=offset+length
        if check.digest()!=outside.digest(): raise ValueError("outside digest mismatch")
        if tmp.stat().st_size!=size: raise ValueError("logical size mismatch")
        os.replace(tmp,destination)
        return dict(logical_bytes=size,allocated_bytes=destination.stat().st_blocks*512,source_sha256=whole.hexdigest(),outside_sha256=outside.hexdigest(),regions=records)
    except BaseException:
        try: tmp.unlink(missing_ok=True)
        except OSError: pass
        raise
