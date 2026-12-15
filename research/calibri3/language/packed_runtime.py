"""Research packed runtime migration; no full dense cache, no resident int64 indices.
Direct C GEMV for single positions, bounded C decoded row slabs for multi-token BLAS.
The physical loader is still the legacy research loader; conversion is lossless and one-way
within the isolated inference process. This is not a final standalone runtime."""
import ctypes as C
import subprocess,tempfile
from pathlib import Path
from types import MethodType
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from v176.operators import TrainLinear,TrainEmbedding
from research.calibri2.fusion_growth.g05_134m_joint import SixMLP

U8=np.ctypeslib.ndpointer(dtype=np.uint8,flags="C_CONTIGUOUS")
I64=np.ctypeslib.ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
FLOAT=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
SIZE=C.c_size_t
UINT=C.c_uint

class PackedRuntime:
    def __init__(self,sources):
        assert len(sources)==409 and len({id(s) for s in sources})==409
        self.tmp=tempfile.TemporaryDirectory()
        so=Path(self.tmp.name)/"packed.so"
        subprocess.run(["cc","-O3","-march=native","-ffp-contract=off","-fopenmp","-fPIC","-shared",str(Path(__file__).with_name("packed_kernel.c")),"-o",str(so)],check=True)
        self.lib=C.CDLL(str(so))
        self.lib.pack_codes.argtypes=[I64,SIZE,UINT,U8,SIZE]
        self.lib.slab.argtypes=[U8,SIZE,FLOAT,FLOAT,SIZE,SIZE,UINT,SIZE,SIZE,FLOAT]
        self.lib.gemv.argtypes=[U8,SIZE,FLOAT,FLOAT,SIZE,SIZE,UINT,FLOAT,FLOAT]
        for name in ("pack_codes","slab","gemv"):getattr(self.lib,name).restype=C.c_int
        self.fields={};self.used=set();self.counts=Counter()
        self.old_index_bytes=0;self.packed_bytes=0;self.field_bytes=0
        self.scratch=torch.empty((128*max(s.shape[1] for s in sources),),dtype=torch.float32)
        for s in sources:
            s.clear()
            ids=s.codes.detach().cpu().contiguous().numpy().reshape(-1)
            assert ids.dtype==np.int64 and len(ids)==s.shape[0]*s.shape[1]//8
            bits=max(1,int(ids.max()).bit_length());assert bits<=5
            p=np.empty((len(ids)*bits+7)//8,np.uint8)
            assert self.lib.pack_codes(ids,len(ids),bits,p,len(p))==0
            with torch.no_grad():c,a=s.fields()
            c=np.ascontiguousarray(c.detach().cpu().numpy(),dtype=np.float32)
            a=np.ascontiguousarray(a.detach().cpu().numpy(),dtype=np.float32)
            assert c.shape[0]>=1<<bits and c.shape[1]==8 and a.shape==(s.shape[0],)
            assert np.isfinite(c).all() and np.isfinite(a).all()
            self.fields[id(s)]=(p,c,a,s.shape,bits)
            self.old_index_bytes+=ids.nbytes;self.packed_bytes+=p.nbytes
            self.field_bytes+=c.nbytes+a.nbytes
            del ids
            s.codes=torch.empty(0,dtype=torch.int64)
            def forbidden(self):raise RuntimeError("Unexpected dense source reconstruction")
            s.forward=MethodType(forbidden,s)
        assert self.old_index_bytes==133693440
        assert all(s.codes.numel()==0 and s.cached is None for s in sources)
        runtime=self
        def linear(m,x):return runtime.linear(x,m.source)
        def embedding(m,ids):return runtime.embedding(ids,m.source)
        def mlp(m,x):
            quint=m.first;quad=quint.first;triple=quad.first;wide=triple.first;orig=wide.first
            def apply(g,u,d):
                return runtime.linear(orig.act_fn(runtime.linear(x,g))*runtime.linear(x,u),d)
            a=orig(x)
            b=apply(wide.second_gate,wide.second_up,wide.second_down)
            c=apply(triple.third_gate,triple.third_up,triple.third_down)
            d=apply(quad.fourth_gate,quad.fourth_up,quad.fourth_down)
            e=apply(quint.fifth_gate,quint.fifth_up,quint.fifth_down)
            f=apply(m.sixth_gate,m.sixth_up,m.sixth_down)
            return .25*(a+f)+.25*b+.125*c+.0625*(d+e)
        TrainLinear.forward=linear;TrainEmbedding.forward=embedding;SixMLP.forward=mlp

    def slab(self,s,start,count):
        p,c,a,(rows,cols),bits=self.fields[id(s)]
        assert count<=128 and count<rows
        buf=self.scratch[:count*cols].reshape(count,cols)
        assert self.lib.slab(p,len(p),c,a,rows,cols,bits,start,count,buf.numpy())==0
        self.counts["row_slabs"]+=1
        return buf

    def linear(self,x,s):
        assert not torch.is_grad_enabled() and x.device.type=="cpu" and x.dtype==torch.float32
        p,c,a,(rows,cols),bits=self.fields[id(s)]
        self.used.add(id(s));flat=x.reshape(-1,cols).contiguous()
        out=torch.empty((len(flat),rows),dtype=x.dtype)
        if len(flat)==1:
            assert self.lib.gemv(p,len(p),c,a,rows,cols,bits,flat.numpy(),out.numpy())==0
            self.counts["direct_gemv"]+=1
        else:
            step=min(128,max(1,rows//2))
            for start in range(0,rows,step):
                n=min(step,rows-start)
                out[:,start:start+n]=F.linear(flat,self.slab(s,start,n))
            self.counts["bounded_prefill"]+=1
        return out.reshape(*x.shape[:-1],rows)

    def embedding(self,ids,s):
        self.used.add(id(s));rows,cols=self.fields[id(s)][3]
        flat=ids.reshape(-1);unique,inv=torch.unique(flat,return_inverse=True)
        data=torch.empty((len(unique),cols),dtype=torch.float32)
        for i,r in enumerate(unique.tolist()):
            assert 0<=r<rows
            data[i].copy_(self.slab(s,r,1)[0])
        self.counts["gather_embedding"]+=1
        return data[inv].reshape(*ids.shape,cols)

    def report(self):
        return {"packed_sources":len(self.fields),"used_sources":len(self.used),
                "old_index_bytes":self.old_index_bytes,"packed_index_bytes":self.packed_bytes,
                "runtime_FP32_field_bytes":self.field_bytes,"row_scratch_bytes":self.scratch.numel()*4,
                "counts":dict(self.counts)}
