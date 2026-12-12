"""A9.10b independent-role joint synthetic parity, including the second graph and planner."""
import ctypes as C
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import torch
from .native_nra_joint_torch import Joint
from .native_nra_structure_torch import Structure
from .native_npa_torch import Planner
from .native_a99_independent_roles import IndependentRoles
from .native_a910_role_parity import main as structured_test

def main():
    structured_test()
    root=Path(__file__).parent
    rng=np.random.default_rng(20261202)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);so=d/"joint.so";layout=d/"layout.c"
        layout.write_text('#include "native_nra_joint.h"\nsize_t graph_size(void){return sizeof(NraGraphPlan)/sizeof(float);}\nsize_t project_size(void){return sizeof(NraProjector)/sizeof(float);}\nsize_t joint_size(void){return sizeof(NraJointPlan)/sizeof(float);}\n')
        subprocess.run(["cc","-O2","-std=c11","-shared","-fPIC","-DCALIBRI_A910_INDEPENDENT_ROLES","-I",str(root),str(layout),
            *[str(root/f) for f in ("native_nra_structured.c","native_nra_project.c","native_a910_independent_roles.c","native_nra_graph.c","native_nra_joint.c","native_npa.c")],
            "-lm","-o",str(so)],check=True)
        lib=C.CDLL(str(so))
        for name in ("graph_size","project_size","joint_size"):
            getattr(lib,name).restype=C.c_size_t
        ng,np_,nj=lib.graph_size(),lib.project_size(),lib.joint_size()
        graph=(rng.normal(size=ng)*.03).astype("f4")
        joint=(rng.normal(size=nj)*.03).astype("f4")
        joint[:320]=1.;joint[-3:]=.4
        gp=d/"graph.bin";jp=d/"joint.bin";bp=d/"balance.bin"
        gp.write_bytes(np.zeros(np_,dtype="f4").tobytes()+graph.tobytes())
        jp.write_bytes(joint.tobytes());bp.write_bytes(np.zeros(1,dtype="f4").tobytes())
        model=Joint([None]*5+[gp,jp,bp])
        ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
        gf,old,new=lib.nra_graph,lib.nra_joint,lib.nra_joint_a910
        gf.argtypes=[ptr,ptr,C.c_size_t,ptr,ptr,ptr,ptr]
        old.argtypes=[ptr,ptr,ptr,C.c_size_t,ptr,ptr];new.argtypes=old.argtypes+[ptr]
        gf.restype=old.restype=new.restype=C.c_int
        def native(h,w):
            t=h.shape[1];h=h.copy()
            g=np.zeros(38*t,dtype="f4");out=np.zeros(1394,dtype="f4")
            assert gf(graph,h,t,g[:6*t],g[6*t:14*t],g[14*t:30*t],g[30*t:])==0
            args=(graph,joint,h,t,g,out)
            assert (old(*args) if w is None else new(*args,w))==0
            return out,g
        worst=effect=grad=0.
        for t in (2,7,23):
            h=rng.normal(size=(12,t,320)).astype("f4");ht=torch.from_numpy(h)
            base,g0=native(h,None)
            m=IndependentRoles()
            def packed():
                return torch.cat([v.detach().flatten() for v in (m.basis,m.query,m.gain)]).numpy()
            zero=packed()
            z,gz=native(h,zero)
            assert np.array_equal(base,z) and np.array_equal(g0,gz)
            original=model(ht,ht[5]);ident=model(ht,ht[5],independent_roles=m)
            assert torch.equal(original[0],ident[0])
            ident[2].square().sum().backward()
            assert m.gain.grad is not None and torch.isfinite(m.gain.grad).all()
            grad=max(grad,float(m.gain.grad.abs().max()))
            w=rng.normal(size=8).astype("f4")
            with torch.no_grad():m.gain.copy_(torch.from_numpy(w))
            o,g=native(h,packed())
            b,r,a,_,g2,comp,actions,trace,event=model(ht,ht[5],independent_roles=m)
            ref=torch.cat([v.flatten() for v in (comp,r,actions,trace,event)]).detach().numpy()
            gref=torch.cat([v.flatten() for v in g2]).detach().numpy()
            err=max(float(np.max(np.abs(o-ref))),float(np.max(np.abs(g-gref))))
            assert err<.002,(t,err)
            worst=max(worst,err)
            effect=max(effect,float(np.max(np.abs(o[960:1280]-base[960:1280]))))
        assert effect>1e-6 and grad>1e-10
        print("A910_JOINT_PARITY_OK",{"max_error":worst,"raw_effect":effect,"gradient":grad,"zero_identity":True})
if __name__=="__main__":main()
