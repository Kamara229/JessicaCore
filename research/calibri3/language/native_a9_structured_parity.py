"""A9.3 integration parity for the physical structured NRA stage."""
import ctypes as C
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import torch
from .native_nra_structure_torch import Structure
from .native_a9_role_contrast import RoleContrast
from .native_a9_role_parity import main as contrast_test

def main():
    contrast_test()
    torch.set_num_threads(2)
    rng=np.random.default_rng(20261201)
    root=Path(__file__).parent
    with tempfile.TemporaryDirectory() as d:
        lib=Path(d)/"structure.so"
        subprocess.run(["cc","-O2","-std=c11","-shared","-fPIC","-DCALIBRI_A9_ROLE_CONTRAST",
            *[str(root/f) for f in ("native_nra_structured.c","native_nra_project.c","native_a9_role_contrast.c")],
            "-lm","-o",str(lib)],check=True)
        so=C.CDLL(str(lib))
        ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
        old=so.nra_structured;new=so.nra_structured_a9
        old.argtypes=[ptr,ptr,C.c_size_t,ptr,ptr,ptr,ptr,ptr]
        new.argtypes=old.argtypes+[ptr]
        old.restype=new.restype=C.c_int
        # Derive the serialized plan length from the same existing fields.
        n=Structure(torch.zeros(200000)).end
        raw=(rng.normal(size=n)*.03).astype("f4")
        raw[:320]=1.
        model=Structure(torch.from_numpy(raw))
        worst=0.;effect=0.;grad=0.
        for t in (2,7,31,128):
            h=rng.normal(size=(12,t,320)).astype("f4")
            states=rng.normal(size=(t,6)).astype("f4")
            minis=rng.normal(size=(t,8)).astype("f4")
            memory=rng.normal(size=(t,16)).astype("f4")
            arcs=rng.normal(size=(8,t)).astype("f4")
            g=tuple(torch.from_numpy(x) for x in (states,minis,memory,arcs))
            ht=torch.from_numpy(h)
            baseline=np.empty(320,dtype="f4")
            assert old(raw,h,t,states,minis,memory,arcs,baseline)==0
            contrast=RoleContrast()
            zero=np.zeros(8,dtype="f4")
            out=np.empty_like(baseline)
            assert new(raw,h,t,states,minis,memory,arcs,out,zero)==0
            assert np.array_equal(baseline,out)
            bt=model(ht,g)
            zt=model(ht,g,contrast)
            assert torch.equal(bt,zt)
            zt.square().sum().backward()
            assert contrast.logits.grad is not None and torch.isfinite(contrast.logits.grad).all()
            grad=max(grad,float(contrast.logits.grad.abs().max()))
            w=rng.normal(size=8).astype("f4")
            with torch.no_grad():contrast.logits.copy_(torch.from_numpy(w))
            assert new(raw,h,t,states,minis,memory,arcs,out,w)==0
            expected=model(ht,g,contrast).detach().numpy()
            err=float(np.max(np.abs(out-expected)))
            assert err<2e-5,(t,err)
            worst=max(worst,err)
            effect=max(effect,float(np.max(np.abs(out-baseline))))
        assert effect>1e-6 and grad>1e-8
        print("A9_STRUCTURED_PARITY_OK",{"max_error":worst,"effect":effect,"gradient":grad,"zero_identity":True})
if __name__=="__main__":main()
