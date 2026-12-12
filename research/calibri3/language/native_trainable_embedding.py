"""Single physical tied embedding, differentiable input AND full readout.
Appended vocab rows derive from the current original rows with native
double-precision averaging, FP16 rounding and immutable recipe patches.
Dense tensors are transient training views, never optimizer parameters."""
import struct
import numpy as np
import torch
from torch import nn
from .native_late_weights import records,ste
from .native_full_ffn_model import ScaledMatrix

class TiedEmbedding(nn.Module):
    def __init__(self,plans,recipe):
        super().__init__()
        self.raw=plans[0].read_bytes();rec=records(self.raw)
        self.matrix_id=struct.unpack_from("<I",plans[1].read_bytes())[0]
        self.matrix=ScaledMatrix(self.raw,rec[self.matrix_id],True)
        assert self.matrix.shape==(49152,320)
        raw=recipe.read_bytes();magic,version,n=struct.unpack_from("<4sII",raw)
        assert (magic,version,n)==(b"C3VX",1,4096)
        off=12;src=[];dst=[];counts=[];patch=np.zeros((n,320),np.float32);mask=np.zeros((n,320),bool)
        for i in range(n):
            k,p=struct.unpack_from("<HH",raw,off);off+=4
            ids=struct.unpack_from("<"+"H"*k,raw,off);off+=2*k
            assert 1<=k<=128 and max(ids)<49152
            src.extend(ids);dst.extend([i]*k);counts.append(k)
            for j in range(p):
                ix,val=struct.unpack_from("<HH",raw,off);off+=4
                patch[i,ix]=np.array([val],dtype="<u2").view("<f2")[0]
                mask[i,ix]=True
        assert off==len(raw)
        self.register_buffer("source",torch.tensor(src,dtype=torch.long))
        self.register_buffer("destination",torch.tensor(dst,dtype=torch.long))
        self.register_buffer("counts",torch.tensor(counts,dtype=torch.float64)[:,None])
        self.register_buffer("patch",torch.from_numpy(patch))
        self.register_buffer("patch_mask",torch.from_numpy(mask))
    def weights(self):
        m=self.matrix
        old=ste(m.centers).index_select(0,m.codes.reshape(-1)).reshape(m.shape)*m.actual_scales()[:,None]
        # CPU f64 is required for exact original recipe semantics. Index-add
        # on CPU accumulates rows in recipe order; no cached stale new rows.
        assert old.device.type=="cpu"
        total=torch.zeros((4096,320),dtype=torch.float64,device=old.device).index_add(0,self.destination,old[self.source].double())
        new=ste((total/self.counts).float())
        return old,torch.where(self.patch_mask,self.patch,new)
    @torch.no_grad()
    def save(self,path,require_changes=True):
        m=self.matrix;raw=bytearray(self.raw);allowed=np.zeros(len(raw),dtype=bool);counts={}
        for name,offset,v in (("centers",m.center_offset,m.centers),("scales",m.scale_offset,m.actual_scales())):
            b=v.detach().cpu().numpy().astype("<f2").tobytes()
            assert np.isfinite(np.frombuffer(b,dtype="<f2")).all()
            counts[name]=int(np.count_nonzero(np.frombuffer(b,dtype="<u2")!=np.frombuffer(self.raw[offset:offset+len(b)],dtype="<u2")))
            allowed[offset:offset+len(b)]=True;raw[offset:offset+len(b)]=b
        diff=np.frombuffer(raw,dtype=np.uint8)!=np.frombuffer(self.raw,dtype=np.uint8)
        assert not np.any(diff&~allowed) and len(raw)==len(self.raw) and (not require_changes or all(n>0 for n in counts.values()))
        path.write_bytes(raw)
        return {"changed_fields":counts,"changed_bytes":int(diff.sum()),"bank_bytes":len(raw),"matrix_id":self.matrix_id,"other_matrices_unchanged":True}
