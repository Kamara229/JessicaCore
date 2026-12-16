import hashlib, struct, os
from pathlib import Path
import zstandard as zstd

class ExpertArchive:
    """K22X compatible writer. Commit only after independent disk decode."""
    def __init__(self,path,size,block_bytes,step):
        self.path=Path(path);self.tmp=self.path.with_suffix(".partial")
        if size<=0 or step<=0 or step>1048576 or size%block_bytes or step%block_bytes:
            raise ValueError("invalid archive geometry")
        self.size=size;self.bs=block_bytes;self.step=step
        self.count=(size+step-1)//step;self.buf=bytearray();self.h=hashlib.sha256()
        self.written=0;self.records=0;self.byte_exact=False
    def __enter__(self):
        self.f=self.tmp.open("xb")
        self.f.write(struct.pack("<4sQIII",b"K22X",self.size,self.step,self.count,self.bs))
        return self
    def emit(self,raw):
        plane=b"".join(raw[i::self.bs] for i in range(self.bs))
        enc=zstd.ZstdCompressor(level=9).compress(plane)
        mode=int(len(enc)<len(raw));data=enc if mode else raw
        self.f.write(struct.pack("<BI",mode,len(data)));self.f.write(data);self.records+=1
    def write(self,data):
        self.written+=len(data)
        if self.written>self.size:raise ValueError("archive overflow")
        self.h.update(data)
        for off in range(0,len(data),self.step):
            self.buf.extend(data[off:off+self.step])
            while len(self.buf)>=self.step:
                self.emit(bytes(self.buf[:self.step]));del self.buf[:self.step]
    def __exit__(self,typ,val,tb):
        try:
            if typ:return False
            if self.buf:self.emit(bytes(self.buf))
            if self.written!=self.size or self.records!=self.count:raise ValueError("short archive")
            self.f.write(self.h.digest());self.f.flush();os.fsync(self.f.fileno());self.f.close()
            h=hashlib.sha256()
            with self.tmp.open("rb") as f:
                assert struct.unpack("<4sQIII",f.read(24))==(b"K22X",self.size,self.step,self.count,self.bs)
                for i in range(self.count):
                    mode,n=struct.unpack("<BI",f.read(5));raw=f.read(n)
                    expected=min(self.step,self.size-i*self.step)
                    if mode==1:
                        plane=zstd.ZstdDecompressor().decompress(raw,max_output_size=expected)
                        raw=bytearray(expected);nb=expected//self.bs
                        for j in range(self.bs):raw[j::self.bs]=plane[j*nb:(j+1)*nb]
                    elif mode!=0:raise ValueError("bad mode")
                    if len(raw)!=expected:raise ValueError("bad block size")
                    h.update(raw)
                if f.read(32)!=h.digest() or f.read(1) or h.digest()!=self.h.digest():raise ValueError("archive digest mismatch")
            self.source_sha256=h.hexdigest();os.replace(self.tmp,self.path);self.byte_exact=True
        finally:
            if not self.f.closed:self.f.close()
            if not self.byte_exact:self.tmp.unlink(missing_ok=True)
        return False
