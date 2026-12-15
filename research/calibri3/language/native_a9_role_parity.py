"""A9.2: native C/PyTorch role-contrast parity, independent of weights."""
import ctypes as C
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import torch
from .native_a9_role_contrast import RoleContrast,self_test

def main():
    self_test()
    with tempfile.TemporaryDirectory() as d:
        so=Path(d)/"contrast.so"
        subprocess.run(["cc","-O2","-std=c11","-shared","-fPIC",str(Path(__file__).with_name("native_a9_role_contrast.c")),"-lm","-o",str(so)],check=True)
        fn=C.CDLL(str(so)).a9_role_contrast
        ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
        fn.argtypes=[ptr,ptr,ptr,C.c_size_t,ptr,ptr];fn.restype=C.c_int
        rng=np.random.default_rng(20261130)
        err=0.
        for t in (2,3,17,128,512):
            v=rng.normal(size=(t,32)).astype("f4")
            s=rng.normal(size=t).astype("f4")
            a=(rng.normal(size=(8,t))*9).astype("f4")
            for w in (np.zeros(8,dtype="f4"),rng.normal(size=8).astype("f4")):
                m=RoleContrast()
                with torch.no_grad():m.logits.copy_(torch.from_numpy(w))
                expected=m(torch.from_numpy(v),torch.from_numpy(s),torch.from_numpy(a)).detach().numpy()
                out=np.zeros(32,dtype="f4")
                assert fn(v,s,a,t,w,out)==0
                assert np.allclose(out,expected,rtol=2e-5,atol=2e-6),(t,out,expected)
                if not w.any():assert not out.any()
                err=max(err,float(np.max(np.abs(out-expected))))
        print("A9_NATIVE_PARITY_OK",err)
if __name__=="__main__":main()
